# Approved UBX experiments: O3, O4, CQ-tail decoupling

User approved one independent implementation of each of the three discussed
optimization directions, then environment correctness/performance tests.
All candidates start directly at O1 807f9349393606511390db7a35f004517ab34116.
Do not merge unverified O5 be6ce6c or mix the three changes. Preserve existing
four-SGE wire format, O1 Count/ready order, source lifetime until completion,
per-QP single-owner state, queue wrap/error accounting, product interfaces.
Read repository AGENTS.md. No SHMEM send/poll/quiet calls on DeepEP-owned queues.

## O3 isolated worktree DeepEP-ubx-o1-o3
Implement production WQE encoding with AscendC RegTensor batch computation
inspired by TileXR CompactWqeBatch, keeping the existing 2-WR submission size.
Compare exact wire bytes and numerical/address/endian/tail/ring-wrap cases to
existing scalar encoder using focused CPU/host-stub tests. Real CANN compilation
and device execution remain required. No batching-size or CQ-scheduling change.

## O4 isolated worktree DeepEP-ubx-o1-o4
Implement larger WQE/DB submission granularity in production native UBX sender.
Inspect actual QP grouping: this native path has one peer per sender core (no
SIMT Visit loop); do not invent a Visit representation. Prefer a bounded four-WR
batch as initial candidate vs existing two, handle partial tails, UB scratch
non-aliasing, queue wrap, Pending/CQ accounting and source lifetime. Keep scalar
encoder and completion policy unchanged. Test exact packets and reduced DB count.

## CQ-tail isolated worktree DeepEP-ubx-o1-cqtail
Implement independent completion/send decoupling atop O1: quantify present
per-batch tail CQEs; investigate final-only payload completion vs current tails,
and opportunistic completion work during existing independent local receive.
Preserve completion validation, source and bank lifetimes; no protocol switch to
SHMEM/SO or invented extra data messages. Do not silently remove mandatory Quiet.
Use focused model tests for final-tail retirement, errors, wrap and capacity.

## Deliver/validate
Each agent owns its isolated worktree only. Main agent reviews final diff,
retains essential tests, commits/pushes exact candidate; delegated agent may make
one scoped local commit but never push. Main agent coordinates green exclusively
via HAPI session ad75e2a2-600d-4851-b241-8574ffe32592. Green builds exact native
commit with validated CANN9.3 SHMEM SDK and new runtime. Compare same-round O1
vs each candidate at EP32 B32/M32 H3584 K8 E384 FP8/int32 normal seed20261128,
routeSHA06c289d08a9baa2c92ede587578a66862c25ab2fdddb836c5837d3bca95fda25,
GID actual index1, FD65536, fresh Session/JIT cache. Correctness first, then
warmup10/100iters/tail50 1600rank kernel samples, traceops off. Before launch
poll occupied devices every300s, after launch foreign occupancy marks contended
without abort; preserve health/timeout/cancel and owned cleanup. No green device
commands from subagents. Report actual compiler/device results without confusing
CPU proof or task PROGRESS with hardware success. Do not replay uncertain jobs.
