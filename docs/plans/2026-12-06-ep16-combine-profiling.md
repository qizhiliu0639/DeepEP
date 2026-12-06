# EP16 Combine diagnostic profile

Base: c8fa5f5, isolated diagnostic branch/worktree, CANN9.3/Ascend950PR host81.
Scope: observe mask14 V1/V2 BS32/64/128, graph50 iterations, last10; optional15.
No routing, core split, numerical or completion protocol changes. Keep acceptance artifacts untouched.

1. Add opt-in profile tensor [64,56,128] int64 on the handle; null retains uninstrumented specialization. Separate JIT flag. Records indexed by device generation modulo64, carry generation/rank/mode/BS/core/schema. Export only after original state writeback/drain. Extra diagnostic UB 1024B.
2. Timestamp original stage boundaries and sums of probe intervals/empty probes. Token records distinguish first observation of complete raw and partial flags (not physical arrival). Mark completion SyncAll separately. Preserve all original waits and publication.
3. CPU checks of ABI, production instrumented paths via test stubs, profile record math; target compile and bounded hardware correctness before profiling. Compare normal and instrumented Task Duration; counters measure scalar observed intervals, not exclusive pipeline occupation.
4. Independent wheel/runtime/JIT/log directories on .81, exact diagnostic commit derived from base. Reuse official clock alignment and PipeUtilization collection. Retain raw records+CSV locally, export compact aggregate only.
5. Analyze last10 per-core records, role min/median/max, slowest-rank and median-of-ranks. Use clock model tick conversion and cross-check recorded envelopes against Level1 durations. Report same-card Transit end minus Endpoint send/end, both median and latest Endpoint boundaries. Do not add overlapping spans.
