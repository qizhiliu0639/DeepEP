# DeepEP device RDMA validation

This isolated probe uses SHMEM Host-created QP/MR resources and DeepEP-owned device send/completion. It does not enable the new path in Dispatch.

Source: Choasp/DeepEP `eec8f3339a85aba2f4004ac31aafc0bdc7144321`. Imported `comm/rdma.hpp`, `comm/rdma_wire.hpp`, wire model, probe, and CANN build helpers retain their copyright and the repository BSD 2-Clause license. Native queue normalization and its CPU test are omitted; no TileXR Runtime is linked. The hardware runner currently executes only the P5 single-SGE case. SGL wire support is imported unchanged but is not hardware-qualified by P5.

CPU check:

```sh
cmake -S tests/ubx/device_rdma -B /tmp/deepep-device-rdma-build
cmake --build /tmp/deepep-device-rdma-build
ctest --test-dir /tmp/deepep-device-rdma-build --output-on-failure
```

After P4 verifies the installed SDK, build with `-DBUILD_DEVICE_PROBE=ON -DUBX_SHMEM_ROOT=<verified-sdk>` and the matching CANN environment. Run one process on each server, with rank 0/1, its selected device, verified local GID index, a shared bootstrap endpoint, and the generated ELF:

```text
deepep_rdma_hardware RANK DEVICE GID_INDEX tcp://IP:PORT deepep_rdma_probe.o [TOTAL_WRITES [WRITES_PER_LAUNCH [QP_COUNT [QP_INDEX]]]]
```

Defaults remain 32 writes, eight writes per launch, three QPs and QP1; QP0 is reserved. Total writes are bounded to 16777216, launch size to 1..32 and QP count to the product limit 56. Use the same write count/launch size on both ranks. This runner remains single-SGE only.

For the P5 wrap case, use `65568 32 3 1` after the short candidate smoke test passes. The runner reads and reports actual SQ/CQ depth; wrap acceptance requires all three `sq_wrap_covered`, `cq_wrap_covered`, and `wr16_wrap_covered` fields true. If depth is at least the chosen write count, select a larger bounded count after inspecting the receipt; a payload PASS alone is not wrap PASS.

Persistent queue state is zeroed once, then retained across all launches. The runner tests empty Quiet before and after traffic, verifies all six counters after every launch, changes payload each round and checks every received byte. Each round reuses at most 32 payload slots, with Host barriers before posting, before validation and after both readers finish. No SDK public device send/quiet is used for the tested queue. No device reset is performed.

This validation intentionally includes host synchronization and copies: it is a correctness stress test, not a performance benchmark. Bound the two-peer process group runtime externally and retain stderr progress and the first failure. A successful short case does not replace the wrap case. CPU tests also advance 65568 writes through the model's eight-entry rings; that is not hardware evidence.
