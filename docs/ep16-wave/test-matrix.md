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

## Control layout ABI v5

Wave and PartialDone status slots are grouped by wave for contiguous uncached
reads. Payload offsets and total workspace size are unchanged. Rebuild the
native extension and deploy its matching Python planner and JIT headers on all
ranks; v1/v2/v3/v4 prepared plans are rejected. Do not mix revisions within a collective.

The first reducer is a pure coordinator: it owns no Tasks, scans incoming Wave
and compute-core PartialDone tables, and publishes
32B epoch summaries in unused control space (+192/200 KiB after the first MiB).
The coordinator interleaves incoming/partial scans and MEM publication, while
all Tasks run on higher core indices. Partial joins exclude the coordinator;
ConsumerDone joins include it. Empty incoming stages require no summary stores.
Followers poll only those uncached 32B summaries. Two-bank epoch
checks and ConsumerDone credits still protect reuse.

Status snapshots use UB [84,91) KiB, separate from payload, output, descriptors and
transport scratch. A distinct immutable epoch marker at111 KiB backs the
coordinator's asynchronous summary/MEM writes; Read/Ready never overwrite it.
A single exit drain precedes its ConsumerDone. Compute-core PartialDone markers
still follow completed payload writes and direct-UB writers still acquire peer
credits individually. The kernel allocates 192 KiB. Config, links and per-core ranges
are cached in [112,116) KiB. Immutable descriptors use [128,192) KiB: an entire
core's Send/Task slice when it fits, otherwise bounded chunks. Both bank-specific address tables are prepared and uploaded by native Host code
before any launch. Config carries their per-bank lengths; each replay selects
its epoch bank. Only local expert/final output row indices remain base-relative,
so existing tensor binding/Graph APIs are unchanged. Device normalization and its
five-region search are absent.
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

## P3 validation

P3 is based on e95287b and the user's BS256 stage analysis. Pure coordination and
Host-bound bank descriptors change the prepared ABI to4. Native preparation
validates original offsets/row bounds before deriving device addresses. Only
actual remote partial destinations need a Host peer mapping; URMA/MemStream send
destinations retain relative workspace offsets as required by those transports.
The original immutable plan is retained for validation and reference checks.

Check both banks, stale summaries, empty waves, skewed Dispatch, mixed raw and
weighted outputs, direct-UB credits, asynchronous marker lifetime, and rejection
of task ranges on the coordinator. Build the native extension as well as device
kernels; do not reuse an ABI3 wheel. Use BS256 and historical baseline data only.
Summary-publish timings include pipeline effects; predicted savings and a
116.88us target are hypotheses until device runs establish them. WQE batch64 is
outside this change: its existing builder has32 lanes.

### Clock exchange v2 after P3

P3 `f70dcf5` did not produce accepted latency: `.79` failed during initial
HCCL initialization; `.81` rejected rank 8/9 held-out clock residuals with both
20-second and 2-second calibration spans. These failures remain preserved.

The clock exchange now timestamps sends before publication and receives after
the matching uncached read completes. Transfer midpoints could exclude the true
offset from the computed RTT uncertainty even with identical clocks. A CPU test
executes the actual Publish/Poll bodies against such a causal transfer trace.
Native capability v2 requires a matching wheel on all ranks. The model fit,
75% valid-sample requirement, holdout validation and strict alignment gate are
unchanged. Full native/AOT rebuilding and device validation are still required;
the CPU regression does not prove that all prior calibration failures share this
cause. Reuse the historical BS256 baseline and disclose its older clock version.

## FM MEM owner scaling

ABI v5 adds `fm_owners_per_peer` (benchmark flag
`--wave-fm-owners-per-peer`), default 1. MEM accepts 1, 2, 3, or 4; URMA
requires 1. Tokens are split across independent owner lanes, and consumers
wait for every registered lane before reading a wave. Four lanes fit exactly
in the first 512 KiB of the existing control region; payload addresses and
workspace capacity do not grow.

For 4x4 MEM with six Clos owners, 3/4 FM owners per peer use 9/12 FM cores,
six Clos sender cores, one coordinator, and 40/37 compute cores. The native
inspection must show six active URMA queues with one writer each. The unchanged
compact11 Session may still allocate eleven queues; active and allocated counts
are distinct.

Screen the 1/3/4-owner configurations at BS256 and BS512 against same-host P3
and baseline results. Require eager and signed Graph replay exactness, aligned
clocks, and process-occupancy evidence before accepting latency. This change
does not include grouped PartialDone, token-level readiness, or P4-A transport
optimizations.
