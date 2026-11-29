# DeepEP device RDMA validation

This isolated probe uses SHMEM Host-created QP/MR resources and DeepEP-owned device send/completion. It does not enable the new path in Dispatch.

Source: Choasp/DeepEP `eec8f3339a85aba2f4004ac31aafc0bdc7144321`. Imported `comm/rdma.hpp`, `comm/rdma_wire.hpp`, wire model, probe, and CANN build helpers retain their copyright and the repository BSD 2-Clause license. Native queue normalization and its CPU test are omitted; no TileXR Runtime is linked. P5 qualified only the single-SGE path. The P6 probe adds an explicit four-SGE / two-WR tail-completion mode; its hardware qualification is separate.

CPU check:

```sh
cmake -S tests/ubx/device_rdma -B /tmp/deepep-device-rdma-build
cmake --build /tmp/deepep-device-rdma-build
ctest --test-dir /tmp/deepep-device-rdma-build --output-on-failure
```

After P4 verifies the installed SDK, build with `-DBUILD_DEVICE_PROBE=ON -DUBX_SHMEM_ROOT=<verified-sdk>` and the matching CANN environment. Run one process on each server, with rank 0/1, its selected device, verified local GID index, a shared bootstrap endpoint, and the generated ELF:

```text
deepep_rdma_hardware RANK DEVICE GID_INDEX tcp://IP:PORT deepep_rdma_probe.o [TOTAL_WRITES [WRITES_PER_LAUNCH [QP_COUNT [QP_INDEX [SGES [BATCH_WRITES]]]]]]
```

Defaults remain 32 writes, eight writes per launch, three QPs and QP1; QP0 is reserved. Total writes are bounded to 16777216, launch size to 1..32 and QP count to the product limit 56. Use the same write count/launch size on both ranks. SGES accepts 1 or 4 (default 1); BATCH_WRITES accepts 1 or 2 (default 1). Both ranks must use the same complete case configuration.

For the P5 wrap case, use `65568 32 3 1` after the short candidate smoke test passes. The runner reads and reports actual SQ/CQ depth; wrap acceptance requires all three `sq_wrap_covered`, `cq_wrap_covered`, and `wr16_wrap_covered` fields true. If depth is at least the chosen write count, select a larger bounded count after inspecting the receipt; a payload PASS alone is not wrap PASS.

Persistent queue state is zeroed once, then retained across all launches. The runner tests empty Quiet before and after traffic, verifies all six counters after every launch, changes payload each round and checks every received byte. Each round reuses at most 32 payload slots, with Host barriers before posting, before validation and after both readers finish. No SDK public device send/quiet is used for the tested queue. No device reset is performed.

This validation intentionally includes host synchronization and copies: it is a correctness stress test, not a performance benchmark. Bound the two-peer process group runtime externally and retain stderr progress and the first failure. A successful short case does not replace the wrap case. CPU tests also advance 65568 writes through the model's eight-entry rings; that is not hardware evidence.

## P6 minimum SGL and tail-completion case

After the final `ROCE_1825_MAX_SGE_NUM` source receipt, run bounded, isolated two-peer cases in this order, stopping on the first device error:

1. `32 8 3 1 1 1`: unchanged single-SGE control on the new binary.
2. `32 8 3 1 4 1`: four-SGE gather, one signaled WRITE per submission.
3. `32 8 3 1 4 2`: two four-SGE WRITEs per submission, only the tail signaled.
4. `33 7 3 1 4 2`: odd launch lengths and a one-WR final batch.

Every four-SGE WRITE gathers 32/64/32/128 bytes from offsets 0/256/512/768 into a 256-byte contiguous destination. A two-WR batch occupies four 64-byte SQ blocks (256 bytes of scratch), below the CQ scratch beginning at byte320. The program validates gathered bytes against the original field locations, not a contiguous-source approximation.

For case 3, require 32 WRs, 64 SQ blocks and 16 CQEs; case 4 requires 33 WRs, 66 SQ blocks and 19 CQEs. `doorbell_posts` is the submission count implied by the one-publish-per-batch code path and checked CQ boundaries, not a NIC hardware performance counter. Syndrome/status and raw CQ DW0/DW1/DW7 plus expected WR-end/SQ-end are preserved and printed on failure. The official HNS reference interprets a CQ WQEBB position, while the imported completion check uses DW7 high16 against WR sequence; P5 could not distinguish these because one WR used one block. A protocol_error in P6 must be diagnosed from the snapshot, not bypassed by changing test expectations. No eight-SGE mode is introduced. Passing these cases establishes bounded behavior on this QP configuration, not an undocumented general maximum SGE capability.

The approved follow-up wrap case is `65568 32 3 1 4 2`: expect 65568 WRs, 131136 SQ blocks, 32784 CQEs, and all three wrap indicators true for the P5-observed depths. It remains a correctness stress case, not an EP32 or performance result.
