# EP16 receiver counter diagnostic, tier1

> 本文保留P2a历史诊断协议；586当前候选请以[Source-first诊断](ep16-source-first-diagnostic.md)的v3身份、边界及流水说明为准。
This independent diagnostic extends P0 e18443d, whose production parent is P2a
`481dfd1d0e2b96e64200019bb415567a7356b52b`. No P2b/P3 changes are included.
Build a private wheel with `DEEPEP_LL_REFERENCE_PROFILE=ON`, install and JIT cache.
Do not replace the production package. Use the existing `test_ep_low_latency.py`
reference-profile correctness entry (`--ll-reference-profile --ll-timer-iters 3
--skip-perf-test`) with the original EP16 BS32 shape and route arguments.
No hardware run is authorized by a CPU/build result; review this fixed candidate
before scheduling it. The immediate next hardware priority remains the separately
owned optimization candidate when its pin is supplied.

## Counter meaning and placement

All counters are uint64 Scalar state shared by copies of StageTrace. No new
per-token clock, GM log/store, event allocation or business synchronization is
added. Original 32 stage points, traffic and receiver operations are retained.
Counter increments can still perturb Scalar scheduling/register pressure.

|word|field|actual location/meaning|
|---|---|---|
|8|tasks|receiver PlanEnd argument, after successful planning|
|9|issued|ReceiverPayloadsIssued argument, after pending loop|
|10|scan_batches|one per CheckReceiverTasks call, counted after ready classification|
|11|sampled_tasks|sum of pending task count passed to CheckReceiverTasks, includes repeated polls|
|12|ready_hits|sum of readyCount, each task removed once|
|13|pending_passes|outer while(remaining) entries; zero for empty|
|14|pending_rescans|outer passes after the first; passes-1 for nonempty|
|15|ready_chunks|LocalIssueBegin events, each <=4 issue tasks; not a ready scan batch|
|16|output_calls|actual ReceiverDeviceIo::OutputDense entry count|
|17|output_rows|sum of actual OutputDense count arguments|
|18..22|output_count1/2/3/4/other|actual count histogram; other includes0 and>4|
|23|payload_loads|actual ReceiverDeviceIo::Load entry count, excludes flag Sample|

For this P2a EP16 engine `slotsPerGroup=1`, OutputDense is called with count1.
The parser requires tasks==issued==loads==ready_hits==output_rows==output_calls
==output_count1 and zero other histogram bins. Empty receivers retain all-zero
counters and null task-normalized values; nonempty receivers require first-ready,
valid pass/rescan counts and legal1..8 scan/1..4 issue chunk bounds. It exports
per-core raw counters, per-task counter ratios and per-stage ticks/task; fixed
entry/epoch costs remain in those stages and must not be called per-token costs.

## Separate tag/parser and unchanged publication range

New word63 tag `0x45503136524331` (EP16RC1), format
`ep16-receiver-counts-v1`, counter schema1. Existing native header schema4 and
[56,80,8] allocation remain unchanged. Words8..23 are EP16-only counter fields;
this branch's dispatch entry returns after `ubx_dispatch_ep16::Run` and then
DeviceProfile::Finish, without invoking generic phase Marks for these words.
The original stage words96..127 and traffic4..7 keep their meanings. There is no
packet log on this EP16 path. Counter export occurs once after business finish,
in StageTrace::Export; DeviceProfile::Finish publishes the original words0..127
using the last-byte range1023 plus DDR barrier. No word>=128 is written here;
record capacity and flush range need no extension.

`ep16_receiver_counts_parse.py` validates the new tag on all56 cores and uses a
shared strict stage/header validator. The public old P0 parser still accepts
only the old tag, and rejects these new records. ReferenceTrace.complete selects
the new parser first, old P0 second, and the original generic reference parser
otherwise. Old saved P0 and non-EP16 reference records retain their parsers.

## CPU checks / remaining gaps

Tests exercise actual receiver loop template with partial readiness, rescan,
short issue chunks, empty output and 8-slot wrap (DMA endpoints mocked). They
also compile the actual DeviceProfile::Finish with platform stubs and verify
counter/tag persistence, original points,0..127 flush and untouched packet-log
region. Counter events make no clock calls and no live-loop GM export. Parser
checks cover new/old tag rejection, inconsistent counts, empty denominator and
ReferenceTrace complete/save routing.

Target CCE/JIT, device correctness and on-device perturbation remain untested.
Compare hardware results only after existing correctness succeeds. Per-core task
and load distributions can then be compared with TileXR's captured12288tasks
(16ranks×3captures×32tokens×8routes), without treating Scalar counters as DMA busy
or diagnosing slot waits from this tier. Tier2 clocks are intentionally absent.
