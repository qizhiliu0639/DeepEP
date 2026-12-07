# BS32 early token flag Clear

Base9c32215. The matched host81 early-credit gate produced control28.85us, early credit28.33us, RemoteFirst29.00us, both28.50us. Next experiment fixes early credit1/RemoteFirst0,24Send+32Recv,16wires,bucket,eager per-wire flags,dynamic events. Fused state exit, larger splits and bulk flags are excluded because their Mean results did not improve.

Default-off DEEPEP_UBX_EP16_DIRECT_EARLY_CLEAR=1 is Host-admitted only BS32/24Send. After Ready(token) returns true, RunReceive removes that token from pending before Reduce; it cannot be probed or delegated again. Reduce submits Clear before its first payload Issue. Every payload DMA reads15contiguous32-byte blocks (480B), skipping the trailing32-byte flags in each512B fragment. Clear writes only those trailing32-byte blocks, including all8slots and15fragments. Zero source is immutable and was ordered to MTE3 by Init. Output/clear final drain remains; only next local kernel entry publishes bank readiness. A producer cannot overwrite this bank merely because flags became zero. Helper receiver still exclusively owns its transferred token and calls Reduce only after Ready.

Control0 retains the original pending removal and late Clear ordering. Both modes preserve packet bytes, localweights, k-order FP32 arithmetic, input retirement, outputs, state write and bank protocol. No global barrier or flag-readiness relaxation. The local lueelu source clears when remaining==1 before its final Aggregate; that is supporting design context, not proof of this code's correctness or benchmark baseline identity.

25 CPU checks passed in9.97s. Actual production Receiver runs early0/1 with ordinary deferred queues and an adversarial schedule that completes MTE3 clears before each payload read; it asserts every payload packet's trailer is already zero in that schedule while retaining exact output, all960word readiness checks, pending-token scheduling and helper tests. Host parsing, production protocol/layout and wire regressions pass. Sender unchanged from prior62check gate. Native hardware validation pending.

Fresh .81/CANN9.3 isolated gate: early Clear1 smoke4/full17 exact BS32 cases before same-build late0/early1 clock comparison. Early credit1/RemoteFirst0 both cases,seed1,50clock-align graph pure kernel samples. Report slow Mean/P99/tail10, require exact FP32golden and16healthyidle pre/post. No BS64/128, Group4 or multiseed. Stop on first failed phase and preserve logs. Best28.33us vs target25.9us; no Clear gain assumed.

Next requested changes remain pending separate implementation: per-packet immediate posting with a valid event acknowledgement scheme, and batch entry state/send_counts DMA. Do not infer full Vector execution or Clear duration from Scalar issue intervals.

## Host81 result

4c50378dc5019ec013019498428a01e7718423f4 passed4smoke+17full exact BS32 cases,16healthyidle pre/post. Early-credit1/RemoteFirst0 both modes:late Mean/P99/tail10(us)=28.37/30.52/28.59;early=28.69/30.34/28.91. Early Clear regressed Mean0.32us; leave default0. This does not support the hypothesis that Clear accounts for most of the tail, nor the predicted1.2-1.6us gain. Preserve evidence, no replay.

Root /root/deepep-build-validation/ubx-ep16-combine-bs32-early-clear-4c50378-host81-v1
Run bs32-early-clear-gate-1796603217892723612
Wheel SHA256 a49c92ac678b065dcb64cd6b651210901b1d79494a8276bf94296ec38b38c3e7
