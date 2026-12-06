# BS32 fixed hardware event ID ablation

Base55506f1/071ab4c, eager sixteen-wire bucket Direct. Best host81 Mean28.69us; matched profiling plain29.09us and diag29.61us. Same-iteration last-raw→last-state tail2.595us, critical core was Recv in9/10last iterations. Lazy flag rescheduling40cae8b gave28.83→28.81us, no meaningful benefit, so it is excluded. Do not attribute the entire tail to software event management.

The installed CANN9.3 kernel_tpipe_impl.h shows AllocEventID scanning occupancy withsff0 and setting its bit, ReleaseEventID clearing that bit, FetchEventID returning an unoccupied ID without reserving it, and TPipe destructor calling Destroy. A bounded scan of8matching basic API interface implementation headers found3internal Fetch calls, all V_S/S_V. Those types have no long-lived Direct event reservation. This is version-specific supporting evidence, not proof of arbitrary future SDK compatibility.

Add DEEPEP_UBX_EP16_DIRECT_FIXED_EVENTS=0(default)/1. Host admits1 only forBS32 with24Send/32Recv. In that scope, explicitly assign long-lived IDs matching slot ordinals and use ID7 for transient Direct syncs. No Alloc/Release bitmap operation is needed for explicitly owned IDs; every hardware Set/Wait, retirement, output/clear drain and state/bank release remains. Dynamic mode uses the original TPipe APIs through the same wrapper. No SDK private state is modified.

| Role | Direction | Long-lived IDs |
|---|---|---|
|Send|V_MTE2/MTE2_V|input0..1 (or0..5 legacy)|
|Send|MTE3_V/V_MTE3|wire retirement/packed groups0..7 at16wires|
|Recv|V_MTE2|inputs0..5, probe6|
|Recv|MTE2_V|inputs0..5|
|Recv|MTE3_V|outputs0..1|

Send never issues a generic V_MTE3 or MTE3_V transient while its full wire pool is live. Its generic reads, credit and finish use other directions, where ID7 is free. Recv generic V_MTE3 uses7 while output retirement occupies the reverse direction0..1; input/probe IDs leave7 free. Helpers are disabled for the admitted BS32 split. SDK internal V_S/S_V borrowing remains separate from owned data-mover events. All seeded free flags, including unused slots, are consumed on exit. No global barrier, readiness weakening, packet change, weight/math change or Dispatch change.

37 CPU tests passed. Tests inject actual production event wrappers into deferred-DMA/Vector sender and receiver fixtures, compare all payload/padding/flags and numerical outputs, verify no pending flags/allocations remain, and independently count Direct wrapper bitmap calls. Fixed wrapper path makes none; dynamic allocation/release counts match. Those CPU counters do not model SDK-internal V_S/S_V calls. Source tests cover both orders and all0/6/8/12/16-wire options; Host rejects unsupported mode/shape/core configurations. Hardware compatibility remains pending.

Fresh host81 gate:4smoke+17BS32 exact cases for fixed1 before any timing, then same-build dynamic0/fixed1,16wires,bucket,eager,seed1,50clock-aligned graph kernel samples. No BS64/128 or Group4 launch. Preserve Mean/P99/tail10, full raw records and health/occupancy evidence. Keep dynamic default unless a measured benefit is established; target25.9us remains unmet.
