# BS32 negative-only flag probe filter

Base9f5a7eb/bf92e76. Fix24Send+32Recv,16wires,paired posting,early-credit1,entry-read1,RemoteFirst0,late Clear,dynamic events. Latest47b1a54 profile:plain28.32us,diag28.96us,Recv probe16.217us/empty15.448us,plainMTE2ratio0.5365. These motivate a read-volume experiment; they do not prove HBM contention or that a particular tail interval is removable.

Default-off DEEPEP_UBX_EP16_DIRECT_PROBE_FILTER=1 is Host-admitted onlyBS32/24Send. Ready first samples the last32B flag block of each of8packets:address Raw(token,0)+7680-32,DataCopy{8,1,239,0},256requested bytes. ReduceSum64floats withrepeat1. Negative returnsfalse. Positive always executes the original120blocks/960word/3840B DMA and full ReduceSum before anytrue. At valid0,retain the old immediate true behavior. Every stage uses probeFree WaitV_MTE2/Load/MTE2_V/Reduce/SetV_MTE2/V_S. Reuse existingflags/sum/work; no newUB,eventIDs,bank/control,Clear or math change.

A rejected coarse sample requests15xless flag data than an oldfull probe;this is requested DMA data,not a measured HBM bus counter. A positive coarse sample adds256B and one extra synchronization/reduction sequence before the full check. Full false probes can still occur after a coarse positive. Do not assume all polling traffic falls15x or that latency improves.

CPU evidence:Host/protocol/wire23checks passed. Initial Receiver fixture compilation failed because its mock did not declare existing production kPacketBytes;fixed mock and reran Receiver0/1:2passed/2.42s. Production Receiver tests exercise all960missing words;tail64 are rejected by coarse alone and remaining896 require full rejection. Counts verify the full scan is never bypassed ontrue. Existing pending/weights/zero-route/helper/lifetime checks remain. Independent direct_protocol review found no concrete defect in readiness,liveness,stride,UB reuse or event consumption;independent Receiver rerun2passed/2.27s. Native CANN9.3 validation remains pending.

Fresh .81 private build and cache;filtered1 smoke4/full17 exact checks before same-build full0/filtered1 seed1 BS32 clock-align graph50samples. Keep current qualified startup settings. Return slow Mean/P99/tail10 and16healthyidle pre/post. No other batch,seed,posting or Group4 variant in this gate. Stop on first failed check;preserve logs and receipts rather than replaying.

User instruction2026-12-07:do not kill occupying processes;wait until idle. This gate imports only read-only health queries for admission,does not upload/call the old occupancy cleanup helper,and has no process-signalling call. Busy admission waits in15second intervals within the execution budget. On wait exhaustion,preserve WAITING_FOR_IDLE;on worker timeout,preserve RUNNING_AFTER_TIMEOUT without signalling. Continuation first inspects saved state and never reruns completed stages blindly. These statuses do not mean correctness or performance passed.

## Saved hardware result and final admission failure

Candidate af2a7aabe9a99bc79d21cf40674427ece32c5c01 built/imported successfully. Saved evidence shows filtered smoke4/full17 EXACT_PASS and both timing workers exited0. Same-build full0 Mean/P99/tail10(us)=28.49/30.29/28.18;filtered1=28.45/30.67/28.30. Mean difference0.04us is negligible;P99 andtail10 worsened. Do not adopt or repeat just to chase that difference.

Original gate status remains FAIL:after phase complete,the last occupancy snapshot was ok16,busy1,idle16false. A prior post-correctness wait also recordedbusy1. Do not rewrite the original receipt toPASS or claim a fully qualified clean gate. Correctness/worker completion are established;final idle admission was not. Diagnostic verified the active clock_filtered PID no longer exists and a complete root-specific process scan found0processes. No process was signalled;no test was reexecuted. The first diagnostic failed because of nested backslash escaping;compiled read-only scripts then retrieved the evidence.

Root /root/deepep-build-validation/ubx-ep16-combine-bs32-probe-filter-af2a7aa-host81-v1
Run bs32-probe-filter-gate-1796607522531495868
Read-only recovery scripts CrossZoneScript46e2e4ec894731f147f9da6b9c10506bee128d96.

The gate's final occupancy check queried again after its successful post-phase wait,allowing a new occupant to turn complete results into an outerFAIL. Future harnesses should wait for the final read-only idle snapshot before marking completion,and preserve it without immediately replacing it with a racing extra query. This changes status handling only;it does not retroactively change this run's status or justify a performance gain.
