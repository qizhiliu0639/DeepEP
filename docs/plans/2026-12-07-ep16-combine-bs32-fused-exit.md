# BS32 Receiver state write in final MTE3 drain

Base071ab4c/55506f1, dynamic events, eager per-wire flags,16wires,24Send+32Recv. Split4706dd7 did not improve performance:24+32 Mean28.92us,28+28 29.75us,32+24 29.86us. Keep24+32. Bulk and lazy flag changes showed no Mean gain, so excluded here.

Opt-in DEEPEP_UBX_EP16_DIRECT_FUSED_EXIT=0(default)/1, Host admits1 only BS32/24Send. Receiver Init fills only the8generation words actually consumed, ordered by its existing V_MTE3 dependency. No later write touches the generation frame. Owning RunReceive calls Finish(true), which queues32B State(core) from that frame after output/flag-clear submission and before the existing final MTE3_S. It still retires every input/probe/output event and drains MTE3. RunDirect omits its second scalar stamp/write/drain only for owning Receiver cores. Sender/helper cores keep the original final Write. Helper Receiver Finish(false) does not publish owning state. Kernel-local stream ordering and bank entry release remain unchanged.

Correctness relies on final MTE3_S completing every queued output, clear and state store before exit; it does not rely on remote state visibility being a separate bank-release signal. State is read only by the same local core in a later launch; bank credits are still published at next entry. No SyncAll, bank-reuse weakening, payload, weight, accumulation or Dispatch change.

27 CPU checks passed in14.46s: actual Receiver model with deferred per-pipe operations for fused0/1 verifies state8words, output-before-state submission, cleared flags and full queue/event retirement; existing sender, Host parser, protocol and wire regressions pass. Host rejects malformed fused values. Native CANN9.3/Ascend950PR validation remains pending.

Fresh host81 gate: fused1 smoke4/full17 exact cases before same-build legacy/fused comparison. BS32,seed1,24Send,16wires,bucket,50clock-align graph samples, independentFP32golden max_abs0. Return slow Mean/P99/tail10,pre/post16healthyidle. No large BS, Group4, split or repeated-seed sweep. Stop on first failed phase and preserve private logs. Target25.9us remains unmet; no gain is assumed.

Next authorized experiments, after this result: early local credit prefetch with explicit first-use versus retry UB dependencies; RemoteFirst target order; per-packet Store requires distinct acknowledgement/reuse proof and cannot reuse one unconsumed event ID. Keep separate measurement from this exit change.

## Host81 result

a1204d096ce45f4a17df59234e213a25dfd360b2 passed4smoke+17full exact cases,16healthyidle pre/post. Same-build legacy Mean/P99/tail10(us)=28.75/30.60/29.05; fused=28.74/30.25/28.75. No meaningful Mean improvement. Keep default0; the hypothesized0.4-0.6us gain did not materialize. Do not attribute the full measured tail to the second state drain.

Root /root/deepep-build-validation/ubx-ep16-combine-bs32-fused-exit-a1204d0-host81-v1
Run bs32-fused-exit-gate-1796602262786477512
Wheel SHA256 63aa0ce7ddee30c27929eb37b14651b5ba8d3210275b15cdecb3bd2226151b52
