# O1 + O3 CANN 9.3 validation

This branch starts at `c75ae855dbb2673572a739ca61ee65b5e24d6bbb`, whose direct parent is O1 `807f9349393606511390db7a35f004517ab34116`. It preserves the two-WR submission and per-batch completion policy. It does not include O4, O5, final-only-per-QP CQEs, O6 or O7.

The compatibility changes match the isolated package used for device measurements: qualify the register encoder's enum as `AscendC::CMPMODE`, and declare the integer-only `wqe_blocks` helper constexpr. The host register stub uses the same enum namespace as CANN so it no longer masks that compile error.

## Evidence

Host queue-protocol and O3 scalar/vector wire-equivalence tests pass. On hosts 90.90.93.81 and 90.90.93.86, the patched package passed EP32 BS32 dispatch correctness on CANN 9.3.0 / Ascend950PR with RDMA active MTU aligned to 4096. Configuration: H3584, topk8, experts384, FP8/int32 scales, normal routing, do_cpu_sync=0, warmup10, iterations100, perf-tail50, 1600 pooled rank samples.

With `test_ep_low_latency.py --clock-align --clock-align-mode stream`, the completed uncontended samples were:

| Seed | Mean us | P50 us | P90 us | P99 us |
| --- | ---: | ---: | ---: | ---: |
| 20261128 | 33.80030125 | 33.7515 | 34.8761 | 35.75049 |
| 20261129 | 33.8135175 | 33.82 | 34.8454 | 35.6772 |

These are isolated installed-package measurements of the same production header changes, not a fresh wheel build from this assembled Git commit. The five-seed comparison remains incomplete. Other shapes and combine are not qualified by these measurements.
