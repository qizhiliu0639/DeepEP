# UBX O1 + O3 + O4 + O5 fusion

This branch starts at O5 `be6ce6c41ef1bff5d8388cd0b6bbd5fae4ae6e11`, which includes O1. It combines register WQE encoding with four-WR submission batches and retains O5 context and pending-state caching. Two vector encoder calls produce each full four-WR batch. Only the final WR of each batch requests a CQE; partial batches preserve that rule. This is not the final-only-per-QP experiment and does not include O6 or O7.

The encoder uses `AscendC::CMPMODE`; `wqe_blocks` is constexpr. The host encoder test compares all wire bytes with the scalar encoder for one through four WRs, partial tails, SQ/WR wrap and address carries. Host tests do not replace CANN compilation and device correctness checks.

## Device validation

The implementation headers match the isolated package tested on hosts 90.90.93.81 and 90.90.93.86 using CANN 9.3.0, Ascend950PR, EP32, B=M=32, H=3584, K=8, E=384, FP8/int32 scales, normal routing, seed 20261128, dispatch-only, do_cpu_sync=0. RDMA active MTU was aligned to 4096 before each test. Temporary netdev MTU changes were restored afterward.

Both runs passed 32-rank correctness, with no resource contention and confirmed cleanup. Warmup10 / iterations100 / tail50 yielded 1600 pooled rank samples:

| Run | Mean us | P50 us | P90 us | P99 us |
| --- | ---: | ---: | ---: | ---: |
| ubx-fusion-o5-a293aea6eccd | 34.899580625 | 34.7295 | 37.7979 | 39.43414 |
| ubx-batch-control-o5-74971cca3456 | 35.05371875 | 34.6345 | 38.5373 | 41.69652 |

These tests used a private installed package based on the O5 native build; this assembled Git commit has not itself been rebuilt as a wheel. Other shapes and combine were not tested in these runs. O3 alone measured 34.680131875 us, so this fusion has not demonstrated an additional mean-latency improvement over O3.
