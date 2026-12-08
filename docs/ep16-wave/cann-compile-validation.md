# Three-host CANN compilation — 2026-12-08

**Compilation PASS on all three hosts**, at immutable source revision `b638b01403bb10292dda72cfd42f17de948612b3`.

| Host | CANN compiler | Wave main | Reset | Inspect | native configure / `_C` build |
|---|---|---|---|---|---|
| 90.90.93.81 | 9.3.0 | PASS (3.8s) | PASS (3.4s) | PASS (3.3s) | PASS (4.6s / 46.8s) |
| 90.90.93.79 | 9.2.T101 | PASS (3.7s) | PASS (3.3s) | PASS (3.2s) | PASS (4.9s / 44.5s) |
| 90.90.93.188 | 9.2.T101 | PASS (3.8s) | PASS (3.4s) | PASS (3.2s) | PASS (4.7s / 46.4s) |

The three offline device translation units were extracted from the actual Host JIT source strings in `csrc/kernels/ep/ep16_wave.hpp` and `inspect_ep16_wave.hpp`, then compiled with Bisheng `-O2 -std=c++17 -xasc --npu-arch=dav-3510`. Wave's runtime Config implements all four trees; this was not four separate NPU executions. The native CMake target `_C` was built against real CANN, SHMEM, PyTorch and torch_npu headers/libraries. No stub headers were used in these remote builds.

All hosts used frozen-A SHMEM with `HNS_1825`, `hns_1825_pi_on_chip=1`, SDK build identity CANN **9.3.0**, and `libshmem.so` SHA256 `2d72cabfe7b7ca37304ccaeee8fafa6f58a08d613c60583d94040610b68d83bb`. Host79 had no installed identified SDK: an unchanged copy from host188 was unpacked into the task-owned compilation directory. No system SDK was overwritten. On host79/188, compilation with CANN9.2.T101 against this CANN9.3-built SDK passed; this does **not** establish runtime compatibility.

Source archive SHA256: `640f0cd89cfcb36b76dae9f938cf5b94f0789b0961e71d6171a63046283bfe12`.

Green result binding: task `ep16-wave-three-host-compile-hostpass-fix`, iteration **2**, event `green-69cef2bf7d314a2db0b7ac20771f1bf9`. Iteration1 failed during script fetch and executed no script. Final receipt reports all 15 checks exited0 and `device_launch=false`.

Saved green roots (each contains compile-receipt.json and per-stage logs):

- `/root/deepep-build-validation/ep16-wave-compile-b638b01-host81-v1`
- `/root/deepep-build-validation/ep16-wave-compile-b638b01-host79-v1`
- `/root/deepep-build-validation/ep16-wave-compile-b638b01-host188-v1`

The previous revision `a57b7f0` built native and Inspect on host81/188 but failed Wave/Reset Host-pass parsing. The correction isolates device-only UDMA declarations and uses an available synchronous fence default event; all translation units then compiled. Host79's original missing-SDK result remains a failed/blocked baseline, not a passing build.

No NPU kernel, registered expert view, communication operation, Graph replay, correctness test or latency benchmark was executed. Device runtime validation and the documented P1 performance work remain outstanding.
