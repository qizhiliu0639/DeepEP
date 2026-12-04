# EP16 stage diagnosis

> 本文保留P2a历史诊断协议；586当前候选请以[Source-first诊断](ep16-source-first-diagnostic.md)的v3身份、边界及流水说明为准。
This diagnostic branch is based on P2a `481dfd1`. Build a separate wheel with
`DEEPEP_LL_REFERENCE_PROFILE=ON` and use a separate install and JIT cache. Run
`tests/elastic/test_ep_low_latency.py` with the normal shape/correctness arguments,
`--ll-reference-profile --ll-timer-iters 3 --skip-perf-test`. Keep its outputs
separate from production performance results. This is a diagnostic capture, not
an optimized production candidate.

The existing reference tensor stays `[56,80,8]` uint64 words. Word63 tags EP16 P0;
words96–127 hold 32 boundaries. Words4–7 hold MTE2 submission count/bytes and MTE3
submission count/bytes. The existing `DeviceProfile::Finish` publication covers
words0–127. No launch ABI, business synchronization or UB layout is changed.
The recorder adds Scalar clocks/counters and can change scheduling/spills.

The LL dispatch adapter attaches the capture tensor before retaining launch
resources and recording their stream. A capture requires exactly one attached
dispatch; a built diagnostic wheel alone does not establish this binding.

The parser distinguishes 24 senders, 16 lower receivers and 16 upper receivers.
Only core40 emits the LL count-conversion interval, including its three GM reads,
conversion and drained output writes. Other phases cover route publication,
route read and flag wait, source/relay planning, first-hop/direct/relay submission,
receiver planning, first-ready observation, payload loop, drain and epoch join.
Route publication must appear only on core `24 + (rank ^ 2)`; the parser rejects
missing owner records or publication on another core. `epoch_load_submitted`
marks the asynchronous load submission, not completion or data readiness.

All differences use clocks from the same core. Nested phases must not be added.
Submission endpoints are Scalar observations, not DMA execution intervals.
Byte counters sum block lengths times block counts: they exclude strides and UB
padding, include flag polling and epoch IO, and exclude generic bank magic and
diagnostic publication. They are not link-bandwidth measurements. Raw cycles
are retained; reported microseconds use the supplied frequency assumption.
