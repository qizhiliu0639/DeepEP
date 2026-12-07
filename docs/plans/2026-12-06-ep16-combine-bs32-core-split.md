# BS32 sixteen-wire core split ablation

Base071ab4c/55506f1: eager per-wire flags, dynamic events, bucket traversal,16 wire slots. Bulk flags ffd6669 had no Mean benefit on .81 (per-wire28.68us, bulk28.77us), so bulk and fixed-event experiments are excluded from this gate.

Compare24Send+32Recv,28+28,32+24 at BS32 only. Add32 to Host parser, session pin and kernel specialization; Host/device reject32Send outside BS32. Session still rejects split changes. Keep metadata, bank credits, buffers, packet format, FP32 reduction and fences identical.

BS32 all three splits use static token ownership and no helper handshake. With32Send/24Recv, sender ordinals24..31 have no owner; the old unconditional helper polling would hang. Disable helping for BS32 and guard unmatched helper ordinals. Existing large-BS24/28 helping remains. Recv pending loop handles the two-token owners without a new protocol. Max per-sender allocation remains conservatively sized for24Send.

CPU checks execute actual parser/session, target permutation, sender lifetimes, receiver pending scheduling and helper guards. Hardware: fresh .81 private directory/CANN9.3,4smoke+17exact BS32 cases for28/32 before performance, then all3splits withseed1,50 clock-align graph Level1 samples. Bench captures actual split and exact FP32 golden; no BS64/128. Stop on first failure, retain receipt and logs. No latency improvement assumed; best reference remains28.66us vs target25.9us.

26 CPU checks passed in13.98s; after adding explicit all-owner split execution, the changed Receiver check passed again in1.03s. Hardware32Send admission remains pending.

## Host81 result

4706dd7d492017eabf59c77592453a8f02b3a2cb:28/32Send each passed4smoke+17full exact checks. All16 healthy/idle before and after. Same-build seed1/BS32 kernel Mean/P99/tail10(us):24+32=28.92/30.92/28.95,28+28=29.75/31.78/30.10,32+24=29.86/31.59/29.88. More send cores did not improve latency. Retain24+32; no further split sweep planned.

Root /root/deepep-build-validation/ubx-ep16-combine-bs32-core-split-4706dd7-host81-v1
Run bs32-core-split-gate-1796601835421449677
Wheel SHA256 6944ac88ddee39bf2e5f77853cbfe40cbd072b1e60d9d2e290d40930535e9a67
