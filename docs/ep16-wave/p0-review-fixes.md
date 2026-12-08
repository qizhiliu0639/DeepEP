# P0 review corrections — 2026-12-08

These are source corrections and CPU evidence. CANN compilation and NPU validation remain required.

| Review item | Evidence and change | Validation |
|---|---|---|
| DataCopyPad overload/padding | Read transfers are 32B aligned. Use typed-element-count DataCopy; remove the padding-overload dependency. | Strict device-header CPU compile and existing transport control-flow tests |
| Event arguments | Use EVENT_ID5/6 and explicit event_t lane conversions. Stub SetFlag/WaitFlag now requires event_t and no longer supplies a permissive padding overload. | Device-header CPU compile |
| Exact SDK signature | Local SHMEM-ubx-rdma shmem_device_udma.hpp lines 959–974 and 1574–1576 declare uint32_t sync_id. The assertion that int literals necessarily fail these SDK calls is not confirmed by this source. Named enums remain compatible. | Source inspection; target CANN build still pending |
| Public registered expert input | Prepared and WaveCombine expose allocate_registered_expert_view(rows), using the same at_npu::native::from_blob mechanism as csrc/direct/ops/dispatch.cpp. Shape is BF16 [rows,3584], source begins at required_bytes and ends before min(workspace capacity,4GiB). One immutable row count per Prepared. | Bounds/65536-row/lease C++ checks and Python API forwarding; real from_blob device test pending |
| View lifetime | Storage deleter retains a shared lease. Live storage/aliases block explicit Session.close. Tensor attribute retains Session on the original view; aliases do not automatically inherit that attribute. Keep Session alive until collective close. | Shared-lease alias lifetime CPU test and independent review |
| Capacity | Wave Dispatch's public LL path requires exactly 8GiB/rank, not merely Combine's own layout size. Add an early explicit error and document Runtime bytes=8<<30. | Extracted native admission guard compiled/executed including an undersized workspace |

Host ops syntax check uses real pybind11/Python headers but stub ACL/Session/JIT and stub Torch/NPU declarations. The latter do not verify the Torch caster, NPU allocator/from_blob behavior or ABI/linkage. This check must not be described as a complete native build.

P1 topology specialization, descriptor batching, pipelined reduction, compact PartialDone probes and dynamic online planning are unchanged by this patch.

## First real CANN compile

At `a57b7f0`, native `_C` and Inspect compiled on host81 (CANN9.3) and host188 (CANN9.2.T101). Wave/Reset failed before device-code verification: their transport declared SHMEM device-only config and queue types at class/namespace scope during Bisheng's Host pass. The installed SDK does contain those types in its device include branch. `EVENT_ID6` in the default argument was also unavailable in that pass.

Correction: keep only UrmaBatch device-call declarations in the Host pass; compile its queue state, WQE builders and config constants only under the same `__CCE_AICORE__ || __CCE_KT_TEST__` guard used by SHMEM and the existing shared sender. Use `EVENT_ID0` for completed synchronous helper fences. CPU tests now compile both passes, hiding SDK device types in the Host stub. The corrected revision `b638b01` subsequently passed real Wave/Reset/Inspect and native builds on all three hosts; see [the compiler evidence](cann-compile-validation.md). Device execution remains unverified.
