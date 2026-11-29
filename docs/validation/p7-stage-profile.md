# P7 same-core stage diagnostics

Based on P2 f9771b49, unchanged RDMA, task ordering and bank protocol. Set
`DEEPEP_UBX_STAGE_PROFILE=1` before dispatch to allocate a separate NPU int64
`handle.ubx_stage_profile[cores,16,4]`. Default is off; old LL reference tracing
remains rejected for UBX. JIT source includes the on/off definition.

After stream completion, capture `handle.ubx_stage_profile.cpu().tolist()` and
pass to `deep_ep.utils.ubx_stage_profile.decode_stage_profile`. Each row contains
count, summed cycles, first start and last end on that core. Count zero means the
phase did not execute. Receiver timing includes count publication and Prefix
build/wait; do not add nested phases. Relay can execute once per reuse path.

Capture each invocation separately: the handle owns its tensor, so no shared
profiling buffer is reused between invocations. Device writes occur after each
core finishes normal work; eight cache-line publications add diagnostic overhead.
No new inter-core synchronization, hot-path printing or RDMA is added.

Device acceptance pending: P6 completes first, then EP32 BS32/M128 H3584 E384 K8
FP8 int32 Sync0 MT2 both-reuse routed, full six output oracles; compare enabled
and disabled kernel duration with identical inputs/route. Default-off performance
is the comparable baseline. Report raw cycles unless clock frequency is verified;
never subtract clocks across cores/ranks or interpret summed phases as latency.

The product test automatically writes `case_<id>/<mode>/ubx_stages_rank_<rank>.jsonl`
for each validated correctness invocation, after its existing synchronization.
No capture/copy/file operation is added to benchmark loops. Records include run,
case, rank, check round, routing hash and test config. `--skip-check` produces no
validated stage report. Stage12 is own-core Run total (excludes final record flush),
13 is route publication including nested preparation/Quiet, 14 aggregates actual
FlushRemote calls, and 15 is Receiver payload planning/copyout after Prefix load.
Run/Receive/route-publication overlap child stages; never sum them into latency.
