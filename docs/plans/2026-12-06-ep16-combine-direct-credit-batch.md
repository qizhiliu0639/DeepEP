# Direct credit snapshot batching

The c57c0bb diagnostic capture on host188 (CANN9.2.T101, seed1, 24 Send + 32 Recv) measured Direct plain Mean 68.26 / 99.57 / 123.33 us for BS32 / 64 / 128. On the slowest plain rank, instrumented Send-core median credit intervals were 44.149 / 74.792 / 89.533 us, across 10 / 16 / 16 peer snapshots. Receiver empty-probe intervals were 43.895 / 69.207 / 85.573 us. Instrumented Mean was 68.97 / 99.34 / 123.39 us. MTE2 utilization ratios were .7758 / .7901 / .7811. These are scalar-observed overlapping wall intervals, not additive pipe busy times.

Raw capture remains in `/root/deepep-build-validation/ubx-ep16-combine-direct-profile-c57c0bb-host188-v1/direct-stage-profile-1796574544965578049`; the diagnostic candidate remains isolated from this production candidate.

Change only credit sampling: build a mask of targets with pending rows, issue their MTE2 reads into disjoint UB frames, acquire once, issue their Vector comparisons, and acquire the resulting masks once. All eight credit words for each token must still match N-2. Each pass refreshes the snapshots; unready rows remain pending. No target with no pending row is accessed. Data writes, target rotation, reduction order, ClearFlags and helper ownership remain unchanged.

Sender UB becomes 180736 bytes, within the existing conservative 192KiB bound. Layout is compile-time checked against SDK capacity. Each target frame is 4096B and each target mask is 128B, sufficient for admitted BS<=128. No communication GM addresses or ABI change.

Twelve targeted CPU tests passed, including actual production credit sampling with delayed loads until MTE2 acquire, all eight credit words, all-peer/sparse target sets, and pending progress when one target lacks credit. These are not proof of hardware ordering or speed; full device correctness and single-seed clock-align graph measurements are required before selecting the candidate.
