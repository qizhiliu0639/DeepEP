# UBX native TileXR RDMA experiment

This branch adds an opt-in native RDMA transport for UBX Dispatch. It retains DeepEP Python APIs, DeepJIT, output tensors, Session allocation and local MTE. The default transport remains SHMEM. It is an integration candidate, not a validated performance result.

## Build and run

Build the wheel with `DEEPEP_BUILD_TILEXR_RDMA=ON`. The build requires standard `infiniband/verbs.h` and Ascend `ibv_extend.h` ABI 4.2 or later 4.x. The latter can be supplied under `ASCEND_DRIVER_PATH/include`. Native providers dynamically load the installed verbs/HAL libraries; no Host submission fallback is allowed.

Select on all ranks before creating the buffer:

```bash
export DEEPEP_LL_BACKEND=rdma
export DEEPEP_LL_DISPATCH_IMPL=ubx
export DEEPEP_UBX_TRANSPORT=tilexr
# Set DEEPEP_TILEXR_LOCAL_SHMEM_ENDPOINT=tcp://<this-server-IP>:<free-port>.
# All 16 ranks on one server use the same endpoint; servers use distinct endpoints.
export TILEXR_RDMA_MODE=aiv
export TILEXR_RDMA_DMA_MODE=indep_ub
# Set TILEXR_RDMA_DEVICE per local NPU from the verified NIC mapping.
# Set TILEXR_RDMA_DB_MODE=soft or hard to match the verified firmware setup.
```

Use the existing EP process group or StoreGroup. For initial verification use `tests/elastic/test_ep_low_latency.py --dispatch-only --skip-perf-test --num-tokens 32 --num-max-tokens-per-rank 128 --num-experts 384 --num-topk 8 --hidden 3584 --dtype fp8 --do-cpu-sync 0`, with the normal distributed launcher. Do not enable clock alignment: the product clock Kernel still uses SHMEM RDMA and is explicitly rejected for native Sessions. Combine is also rejected.

## Ownership and mapping

SHMEM initializes only MTE in two independent server-local domains (rank % 16, size 16). The existing global endpoint remains part of framework configuration; the local endpoint above is passed to the SHMEM constructor. Global EP identities remain unchanged in the Session and TileXR transport. Local peer lookup converts global ranks to local SHMEM ranks; global rank address bias is preserved for both MTE and native RDMA. The native Session allocates original HBM with aclrtMalloc and supplies it to SHMEM through init_attr_with_buffers for local MTE mapping. TileXR registers that original allocation (including per-AIV staging), not the SHMEM virtual alias. The staging pointer uses the original allocation; MTE peer pointers use the SHMEM alias. TileXR creates independent queues, exchanges metadata through the existing group, and uploads peer-major arrays of 16 device views. Payload worker `core % remoteSendCoresPerGroup` owns its peer QP; the two groups have distinct peers. Route replication uses QP15, one relay owner per destination peer. Core0 sends end-of-round acknowledgements on QP0 only after every role has drained. Changing transport requires a new Session.

The native path restores and saves QP counters, publishes stop/body/head WQEs through MTE3, rings the native doorbell and waits for the batch tail CQE. Source staging stays live until completion. Each aggregate token packet is one WR. The first experiment preserves product fragmented packets and a single contiguous SGE, not TileXR's compact zero-copy 4/8-SGE specialization. This isolates the runtime change; those performance benefits are not yet reproduced.

Native scratch requires 37440 bytes per AIV, included in Host admission and JIT layout. The copied queue protocol does not recycle physical SQ/CQ rings; exhausted queues fail explicitly. Start with bounded correctness rounds and recreate the Session for independent experiments. No long-run stability claim is made.

Explicit `destroy()` synchronizes users, closes native queues and releases MRs, finalizes SHMEM mappings, then frees the original HBM allocation. Failed collective cleanup retains allocations. Python GC does not launch collectives or tear down live native queues.

## Evidence and limits

Source versions and upstream notices are in `third-party/tilexr-rdma/README.md`. CPU integration tests exercise native WQE encoding, one-doorbell batching, tail CQ completion, staging lifetime, native Host initialization and teardown with driver doubles. These do not validate actual NIC access, SHMEM allocation registration compatibility, CANN device compilation or EP32 correctness; each needs target validation.

The original V2 candidate and its ordinary SHMEM Put control both failed at receive Ready checks. This native experiment does not establish SHMEM as the root cause. Do not combine its results with the separate clock CQ trap diagnosis.

Local regression also found three existing failures in `tests/ubx` (benchmark kernel-name helper, POD Combine event expectation, shared Combine layout expectation). All three reproduce unchanged on the earlier `personal/l00826879-put-control` branch. They are not evidence that this native candidate passes the corresponding product paths, and are not changed by this experiment.
