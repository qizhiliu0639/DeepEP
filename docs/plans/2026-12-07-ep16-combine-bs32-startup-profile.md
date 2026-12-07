# BS32 best startup path profiling refresh

Base9f5a7eb/bf92e76. Qualified path:24Send+32Recv,16wires,paired posting,early-credit1,entry-read1,RemoteFirst0,late Clear,dynamic events,eager per-wire flags,FP32 accumulation. Best measured Mean28.19us;matched posting-control28.31us. First-single29.09us/immediate30.04us were slower,early Clear28.69us vs late28.37us was slower. Do not accumulate the predicted gains from rejected experiments. Target25.9us remains unmet.

Reuse the1486252 private profiling machinery already validated on .81, preserving the current startup code. A private handle _ubx_direct_profile Tensor64x56x64int64 is validated fordevice,dtype,shape and512Balignment, retained andrecord_stream-ed before launch. Nonnull profile_out selects a separate JIT macro. Macrooff Clock/Add/Mark are noops. Diagnostic kernel allocates512extra disjointUBbytes and exports512B percore after business state write, into generation%64/core slots. Extra staticUBbound remains. No math, packet,credit,Clear,retirement or business fence changed.

Existing counters plus EntryReadTicks43 and CreditPrefetchTicks44. The latter records only prefetch submission,not DMA completion. All intervals are Scalar-observed wall/issue intervals,not isolated pipe busy time. No new business barriers added to split overlapping operations. Export is after StateEnd and contributes diagnostic overhead to kernel duration.

64 CPU checks passed in52.49s using actual production Sender/Receiver/credit/entry functions with no-op profiling. Independent direct_host review found no concrete reachable Host/parameter/lifetime/UB/GM defect, confirmed startup behavior unchanged and fields43/44; target native/JIT compilation and actual perturbation remain hardware validation requirements. Analysis synthetic checks pass forringlast10,fielddecode and same-iteration maxRaw->maxState subtraction,not subtraction of separately aggregated medians. Compact formatter was tested with long roots and raw evidence remainsprivate.

Fresh .81/CANN9.3 isolated wheel/venv/cache. Seed1 BS32 only,50clock-align graph samples plain followed bydiag,exact independentFP32golden and44800clock-wait records each. Record generationlast10 correspondingiter40-49. Return plain/diag kernel Mean/tail10,Scalar stage coremin/median/max on diag-slowest card and median across16cards,critical receiver/raw/state tail,plain PipeUtilization. Check cycle envelope scale against same-card last10Level1 kernel duration; include export overhead interpretation. Pre/post16healthyidle; stop/preserve on failure. This is diagnostic capture,not another optimization or seed/batch sweep.

## Host81 result

47b1a54a2e70c6d144d2452476fcc1b87ab50c52 PASS,pre/post16healthyidle,plain/diag independent exactFP32golden and44800clock records each. PlainMean28.32us,diag28.96us (perturbation+0.64us);tail10 28.22/28.99us. Both slowest cardsrank0. Diag cycles envelope27.917us versus same-cardkernel10 delta-1.068us (post-StateEnd export contributes overhead).

Diag slow-card coremedian:Send init0.817,entryRead0.363,rowcount0.021,prefetch issue0.013,credit0.319 with1probe,metadata1.688,SenderInit0.506,Send20.575,drain15.849,firstStore4.124,lastStore5.820us. Recv init3.401,probe16.217,emptyProbe15.448,reduceissue0.671,clearissue0.007us. Same-iteration maxraw25.421->maxstate27.917us,tail2.496us,criticalstatewrite0.248us;all10criticalcoresareRecv. PlainpipesVec/Scalar/MTE2/MTE3=0.0893/0.1808/0.5365/0.3490(overlappingratios).

This evidence does not isolate Vector busy duration or prove Clear dominates the tail. Proposed next narrow test:negative-only coarse flag filter reduces empty polling payload from3840B to256B,while everypositive result still requires the original960-word full validation. ProfileMTE2/probeactivity motivates the experiment,not a guaranteed gain.

Root /root/deepep-build-validation/ubx-ep16-combine-bs32-startup-profile-47b1a54-host81-v1
Run bs32-startup-stage-profile-1796605217962930787
Wheel SHA256 0e28a0d93da0b67e8947298452795e833aece661646ce6c1bd59f74a6536c36c
