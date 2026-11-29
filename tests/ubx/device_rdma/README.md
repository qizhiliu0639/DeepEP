# DeepEP device RDMA validation

This isolated probe uses SHMEM Host-created QP/MR resources and DeepEP-owned device send/completion. It does not enable the new path in Dispatch.

Source: Choasp/DeepEP `eec8f3339a85aba2f4004ac31aafc0bdc7144321`. Imported `comm/rdma.hpp`, `comm/rdma_wire.hpp`, wire model, probe, and CANN build helpers retain their copyright and the repository BSD 2-Clause license. Native queue normalization and its CPU test are omitted; no TileXR Runtime is linked. The hardware runner currently executes only the R1 single-SGE case. SGL wire support is imported unchanged but is not hardware-qualified by R1.

CPU check:

```sh
cmake -S tests/ubx/device_rdma -B /tmp/deepep-device-rdma-build
cmake --build /tmp/deepep-device-rdma-build
ctest --test-dir /tmp/deepep-device-rdma-build --output-on-failure
```

After R0 verifies the installed SDK, build with `-DBUILD_DEVICE_PROBE=ON -DUBX_SHMEM_ROOT=<verified-sdk>` and the matching CANN environment. Run one process on each server, with rank 0/1, its selected device, verified local GID index, a shared bootstrap endpoint, and the generated ELF:

```text
deepep_rdma_hardware RANK DEVICE GID_INDEX tcp://IP:PORT deepep_rdma_probe.o
```

The runner requests three QPs, reserves QP0, and uses QP1. It verifies 32 writes across four launches, payload bytes, and SQ/WR/CQ counts. This first case does not cover physical ring or 16-bit counter wrap; those remain R1 acceptance work. Do not start SGL or Dispatch tests until the preceding stage passes. A host bootstrap barrier separates source reuse from remote consumers; local Quiet alone is not a remote-consumer barrier.
