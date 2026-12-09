# EP16 token-ready URMA implementation

Approved: 2026-12-09, user review of external 06_token_urma_design_draft.md.
Base: b9eaad1. Wave unchanged and frozen as comparator.

## Contract

Only EP16 fixed4x4 BS256/512 H3584 K8 capacity512. 21 FM MEM senders,
6 exclusive Clos URMA owners,29 compute cores. Compute is the sole producer
of every Clos stage row, including raw BF16 single-contribution tasks.
Bare 7168B payload plus distinct 32B epoch flags on both paths. RO followed by SO
on the same physical SQ; tailQuiet precedes localDone. No wavejoins.
All56 cores publishConsumerDone aftersource andconsumer retirement; core0
observesall56 thenpublishes15 bank Credits. Reuseepoch>2 waitsCredit>=epoch-2
on every remote writer. Dualbank epoch flags are nevercleared perlaunch.

## Ordered work

A: auditbaseline M4/M5 callpath, event/source lifetime, physicalowner mapping.
B: newindependent hostplan andnativeABI; preserveFP32weights/tasktree fromP3
seed butflattenworkintotokens, removeWave scheduling. Testuniquewriters,
inputproducer mapping,sparse/emptytasks,bankreuse.
C: newpendingtokenkernel, immediateURMA doorbell and32BSO. Bindprivate
immutableplanoutsidecapture, registeredexpertviews andprotocolsessionpin.
D: CPUcontracts, deviceCANN compile, physicalInspectJettys, sixteenrankexact
andGraphreplaytests. Failuresretainprivateevidence; noCPUbarrier workaround.
E: host84 samehostBS256/512 kernel-onlyscreening5warmup20iters. Strictclock
andoccupancy; comparewithP3andexistingbaseline; noforecastacceptedasresult.

Risks: compact11 allocates11 vs6active; packet visibility requires sameSQSO;
metadata pollingandper-tokenSO can dominate; firstversion correctness-first
scheduler is not assumedtoachievebaseline throughput. Deviceproof pending.


## Initial implementation limits

The first kernel reads per-task metadata and probes scalar epoch flags, then
computes one task at a time with explicit source/output retirement. FM also uses
bare rows plus epoch. This is a correctness-first token pipeline, not a claim
that baseline multi-lane compute overlap has already been preserved. Acceptance
and performance screening must keep those two conclusions separate.
The CPU schedule test covers numerical order and retained banks; the separate
rank-skew lifecycle model covers five asynchronous epochs and delayed NIC source
retirement. Neither replaces device visibility/replay evidence.


## SDK action transport revision

All Clos WQEs now use aclshmemx_udma_qp_put_nbi action overloads. Each
ready token contributes a 7168B RO/CQE0 defer and a 32B SO/CQE1 submit
on one fixed owner QP, sharing initialized submit state, UB scratch base and
sync ID. The two-operation batch needs128B scratch; SDK owns SQ wrap and
Doorbell. Payload sources and immutable epoch sources remain live until the
owner's tail QP Quiet. No token scheduler or bank Credit changes accompany
this transport comparison. Hardware compilation, exact replays and timing
must establish SDK compatibility and benefit; no ns/WQE rate is assumed.
